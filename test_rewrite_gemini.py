from llm import rewrite_query

chat_history = [
    {
        "question": "What does TechNova Solutions focus on?",
        "answer": "TechNova Solutions focuses on software engineering and AI-related roles."
    },
    {
        "question": "What about the technical interview?",
        "answer": "Technical interviews may include Data Structures and Algorithms, Python or Java, SQL and DBMS, and Machine Learning fundamentals."
    }
]

question = "What topics are included there?"

rewritten = rewrite_query(
    question,
    chat_history
)

print("Original question:")
print(question)

print("\nRewritten question:")
print(rewritten)