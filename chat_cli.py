"""
Terminal version of the chatbot.   Run with:  python chat_cli.py
Type 'quit' to exit.
"""
from langchain_core.messages import HumanMessage, AIMessage
from config import get_db, get_llm
from rag_engine import prepare, stream_answer, source_name

K = 4                    # how many chunks to retrieve
USE_MULTI_QUERY = False  # True = multi-query + RRF (better coverage, one extra AI call)


def main():
    print("Loading embedding model and database...")
    db = get_db()
    llm = get_llm()
    chat_history = []

    print("Ask me questions about the documents! Type 'quit' to exit.")
    while True:
        question = input("\nYour question: ").strip()
        if not question:
            continue
        if question.lower() == "quit":
            print("Goodbye!")
            break

        prep = prepare(question, chat_history, db, llm, k=K, use_multi_query=USE_MULTI_QUERY)
        if prep["search_question"] != question:
            print(f"(Searched for: {prep['search_question']})")
        if prep["variations"]:
            print("(Query variations: " + " | ".join(prep["variations"]) + ")")

        print("\nAnswer: ", end="", flush=True)
        answer = ""
        for piece in stream_answer(llm, prep["messages"]):
            print(piece, end="", flush=True)
            answer += piece
        print()

        print("Sources: " + ", ".join(sorted({source_name(d) for d in prep["docs"]})))

        chat_history.append(HumanMessage(content=question))
        chat_history.append(AIMessage(content=answer))


if __name__ == "__main__":
    main()
