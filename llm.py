from dotenv import load_dotenv
from google import genai

load_dotenv()

client = genai.Client()
def rewrite_query(question, chat_history):

    conversation = ""

    for chat in chat_history:
        conversation += f"User: {chat['question']}\n"
        conversation += f"AI: {chat['answer']}\n"

    prompt = f"""
Rewrite the user's latest question into a clear,
standalone question using the previous conversation.

Do not answer the question.
Only return the rewritten question.

Previous conversation:
{conversation}

Current question:
{question}

Rewritten question:
"""

    response = client.models.generate_content(
       model="gemini-3.5-flash-lite",
       contents=prompt
)

    return response.text.strip()

def generate_answer(question, context, chat_history):

    conversation = ""

    for chat in chat_history:
        conversation += f"User: {chat['question']}\n"
        conversation += f"AI: {chat['answer']}\n"

    prompt = f"""
You are a document question-answering assistant.

Your job is to answer the user's question using ONLY
the information provided in the document context.

Rules:

1. Use only the document context to answer.
2. Do not use your own general knowledge.
3. Do not make up or assume information.
4. If the answer is not clearly supported by the document
   context, say:
   "I couldn't find this information in the uploaded documents."
5. Keep the answer clear and concise.

Previous conversation:
{conversation}

Document context:
{context}

Current question:
{question}

Answer:
"""

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    return response.text