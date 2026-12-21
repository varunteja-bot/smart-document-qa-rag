from llm import generate_answer

question = "Who is the CEO of TechNova Solutions?"

context = """
TechNova Solutions focuses on software engineering and AI-related roles.
Candidates may go through an online coding assessment, technical interview,
and HR interview. The selection process may vary depending on the role.
"""

chat_history = []

answer = generate_answer(
    question,
    context,
    chat_history
)

print("Question:")
print(question)

print("\nAnswer:")
print(answer)