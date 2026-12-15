
import os

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer, util

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# ==========================================
# 1. LOAD ENVIRONMENT VARIABLES
# ==========================================

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

if not GROQ_API_KEY:
    raise ValueError(
        "GROQ_API_KEY is missing. Please check your .env file."
    )


# ==========================================
# 2. KNOWLEDGE BASE
# ==========================================

docs = [
    "The cat sleeps on the sofa",
    "Dogs love to play fetch",
    "Elephants have great memory",
    "Parrots can mimic speech",
    "Hyderabad is famous for biryani",
    "I cooked pasta for dinner",
    "Mangoes are sweet in summer",
    "Green tea is refreshing",
    "Python is great for AI",
    "Our server crashed last night",
    "Use Git to track code changes",
    "The API returned a 404 error",
    "India won the cricket match",
    "She runs five km every morning",
    "The football final went to penalties",
    "Chess improves concentration",
    "The train to Delhi is late",
    "Book your flight tickets early",
    "Goa has beautiful beaches",
    "Heavy rain flooded the roads"
]


# ==========================================
# 3. CREATE DOCUMENT EMBEDDINGS
# ==========================================

print("\nLoading Sentence Transformer model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

print("Creating document embeddings...")

doc_embeddings = model.encode(
    docs,
    convert_to_tensor=True,
    normalize_embeddings=True
)

print("Embeddings created successfully!")


# ==========================================
# 4. INITIALIZE GROQ LLM
# ==========================================

llm = ChatGroq(
    model=GROQ_MODEL,
    temperature=0.3,
    api_key=GROQ_API_KEY
)


# ==========================================
# 5. CREATE LANGCHAIN PROMPT TEMPLATE
# ==========================================

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are a helpful AI assistant.

        Answer the user's question using only
        the information provided in the context.

        If the answer is not available in the context,
        say that the knowledge base does not contain
        enough information.

        Do not make up information.
        """
    ),
    (
        "human",
        """
        Context:
        {context}

        Question:
        {question}

        Give a simple and clear answer.
        """
    )
])


# ==========================================
# 6. CREATE LANGCHAIN CHAIN
# ==========================================

chain = prompt | llm | StrOutputParser()


# ==========================================
# 7. RETRIEVAL FUNCTION
# ==========================================

def retrieve_documents(question, k=3):

    query_embedding = model.encode(
        question,
        convert_to_tensor=True,
        normalize_embeddings=True
    )

    hits = util.semantic_search(
        query_embedding,
        doc_embeddings,
        top_k=k
    )[0]

    return hits


# ==========================================
# 8. RAG QUESTION ANSWERING FUNCTION
# ==========================================

def ask_question(question):

    print("\nSearching the knowledge base...")

    hits = retrieve_documents(question)

    context = "\n".join(
        docs[hit["corpus_id"]]
        for hit in hits
    )

    print("\nRetrieved Documents:")

    for hit in hits:
        document = docs[hit["corpus_id"]]

        print(
            f"- {document} "
            f"(Similarity: {hit['score']:.3f})"
        )

    print("\nGenerating response using Groq...")

    answer = chain.invoke({
        "context": context,
        "question": question
    })

    return answer


# ==========================================
# 9. INTERACTIVE MINI RAG APPLICATION
# ==========================================

def main():

    print("\n====================================")
    print("         MINI RAG APPLICATION")
    print("====================================")

    print("Ask questions from the knowledge base.")
    print("Type 'q' to exit.")

    while True:

        question = input("\nYour Question: ").strip()

        if question.lower() == "q":
            print("\nThank you for using Mini RAG!")
            break

        if not question:
            print("Please enter a question.")
            continue

        try:

            answer = ask_question(question)

            print("\n========== RAG ANSWER ==========")
            print(answer)
            print("================================")

        except Exception as error:

            print("\nAn error occurred:")
            print(error)


# ==========================================
# 10. RUN APPLICATION
# ==========================================

if __name__ == "__main__":
    main()
