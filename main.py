from langchain.agents import create_agent
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from langchain_chroma import Chroma
import os
from dotenv import load_dotenv

load_dotenv()

class SearchDocsInput(BaseModel):
    query: str = Field(
        description="The actual search phrase or keywords to look up in the database. Example: 'constraint satisfaction problems'"
    )

def main():

    model_choice = input("1. Groq\n"
          "2. Ollama\n"
          "Choose your model provider: ")

    model = ChatGroq(
        model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        temperature=0,
    ) if model_choice == "1" else ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "llama3.2"),
        temperature=0,
    )

    embeddings = OllamaEmbeddings(
        model="nomic-embed-text"
    )

    persist_directory = "./chroma_db"

    if os.path.exists(persist_directory):
        print("\nFound existing database! Loading from disk...")
        vector_store = Chroma(
            persist_directory=persist_directory,
            embedding_function=embeddings
        )
    else:
        print("\nNo existing database found. Reading PDFs...")
        loader = DirectoryLoader(
            path=os.getenv("DOCS_PATH"),
            glob="**/*.pdf",
            loader_cls=PyPDFLoader,
            show_progress=True
        )

        docs = loader.load()
        print(f"Successfully loaded {len(docs)} documents!")

        print("Saving embeddings to Chroma DB for future use...")
        vector_store = Chroma.from_documents(
            documents=docs,
            embedding=embeddings,
            persist_directory=persist_directory
        )
        print("Database saved successfully!")

    @tool(args_schema=SearchDocsInput)
    def search_docs(query: str) -> str:
        """Search the documents for information about AI topics such as local search, constraint satisfaction problems, machine learning and perceptrons. Use this when you need specific technical information from the knowledge base. The tool returns results with citation numbers [1], [2], [3] that you should reference in your answer."""
        results = vector_store.similarity_search_with_score(query, k=3)

        # Format results with citation numbers
        formatted_results = []
        for index, (doc, score) in enumerate(results):
            relevance_percent = round((1 - score) * 100)
            file_name = doc.metadata.get('source', 'Unknown_File.pdf')
            page_num = doc.metadata.get('page', 'Unknown')
            formatted_results.append(
                f"--- SOURCE [{index + 1}] ---\n"
                f"Content: {doc.page_content}\n"
                f"Citation Info: {file_name}, Page {page_num}\n"
            )

        return "\n\n".join(formatted_results) if formatted_results else "No relevant documents found."

    agent = create_agent(
        model,
        tools=[search_docs],
        system_prompt="You are a helpful AI tutor helping me study for my AI exam. "
            "You MUST use the `search_docs` tool when I ask questions with requests for references."
            "When you use information from the search tool, you MUST use inline citations in your text (e.g., [1], [2])."
            "At the very end of your response, you MUST include a bolded 'References' section that lists the exact document name and page number for each source you cited."
            "Do not guess—if the tool has no info, state that clearly, then explain the concept using general AI principles. "
    )

    conversation_history: list[HumanMessage | AIMessage] = []

    print("Instructions:")
    print("   - Type 'reset' to start a new conversation")
    print("   - Type 'exit' or 'quit' to end\n")
    print("=" * 80 + "\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except EOFError:
            print("\nGoodbye! Thanks for chatting!\n")
            break

        if user_input.lower() in ("exit", "quit"):
            print("\nGoodbye! Thanks for chatting!\n")
            break

        if user_input.lower() == "reset":
            conversation_history.clear()
            print("\nConversation reset. Starting fresh!\n")
            continue

        if not user_input:
            continue

        user_message = HumanMessage(content=user_input)
        conversation_history.append(user_message)

        try:
            response = agent.invoke({
                "messages": list(conversation_history),
            })

            agent_message = response["messages"][-1]

            conversation_history.append(AIMessage(content=agent_message.content))

            print(f"\nAgent: {agent_message.content}\n")
            print("=" * 80 + "\n")

        except Exception as e:
            print(f"Error: {e}")


    print(response)

if __name__ == "__main__":
    main()