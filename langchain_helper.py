import os
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.embeddings import GPT4AllEmbeddings
from langchain_google_genai import GoogleGenerativeAI
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from typing import Sequence
from typing_extensions import Annotated, TypedDict

load_dotenv()

CHROMA_PATH = "chroma"


# Embeddings
gpt4all_embeddings = GPT4AllEmbeddings(
    model_name="all-MiniLM-L6-v2.gguf2.f16.gguf",
    gpt4all_kwargs={'allow_download': 'True'}
)

# LLM
llm = GoogleGenerativeAI(
    model="gemini-1.5-flash",
    google_api_key=os.environ['GEMINI_API_KEY']
)

# Global DB and retriever
db = Chroma(persist_directory=CHROMA_PATH, embedding_function=gpt4all_embeddings)
retriever = db.as_retriever(search_type="similarity")


def update_retriever():
    """Reload the Chroma DB and update the retriever after new documents are added."""
    global db, retriever
    try:
        del db
        del retriever
    except NameError:
        pass  # db أو retriever غير موجودين

    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=gpt4all_embeddings)
    retriever = db.as_retriever(search_type="similarity")
    print("Retriever updated with latest documents.")


def contextualize_question():
    """ Reformulate user question into standalone form if it depends on chat history. """
    prompt_text = """
    بالنظر إلى سجل المحادثة وسؤال المستخدم الأخير،
    أعد صياغة السؤال بحيث يكون مفهوماً بدون الاعتماد على المحادثة السابقة.
    لا تجب على السؤال، فقط أعد صياغته إن لزم الأمر.
    """

    question_reformulation_template = ChatPromptTemplate.from_messages(
        [
            ("system", prompt_text),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ]
    )

    return create_history_aware_retriever(llm, retriever, question_reformulation_template)


def answer_question():
    """Create RAG chain: retrieve context + generate answer."""
    answer_prompt = """
    استخدم القطع التالية من السياق للإجابة على السؤال إن وجدت.
    إذا لم تجد أي سياق مفيد، استخدم معرفتك العامة للإجابة.
    اجعل الإجابة بين ٣ و٧ جمل واضحة وموجزة لكن غنية بالمعلومة.

    {context}
    """

    answer_template = ChatPromptTemplate.from_messages(
        [
            ("system", answer_prompt),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ]
    )

    answer_chain = create_stuff_documents_chain(llm, answer_template)
    history_retriever = contextualize_question()
    return create_retrieval_chain(history_retriever, answer_chain)


class State(TypedDict):
    input: str
    chat_history: Annotated[Sequence[BaseMessage], add_messages]
    context: str
    answer: str


# Graph setup
workflow = StateGraph(state_schema=State)
workflow.add_edge(START, "model")


def call_model(state: State):
    rag_chain = answer_question()
    response = rag_chain.invoke(state)

    context_data = response.get("context", "")

    # إذا رجع list نحوله لنص
    if isinstance(context_data, list):
        context_text = " ".join([str(doc) for doc in context_data])
    else:
        context_text = str(context_data)

    # توسيع الشروط: إذا ما في سياق أو الجواب شكله "ما بعرف"
    answer_lower = response["answer"].lower() if "answer" in response else ""
    if (
        not context_text.strip()
        or "no information" in answer_lower
        or "i don't know" in answer_lower
        or "i am not sure" in answer_lower
        or "i cannot find" in answer_lower
        or "لا أعرف" in answer_lower
    ):
        general_answer = llm.invoke(state["input"])
        return {
            "chat_history": [
                HumanMessage(state["input"]),
                AIMessage(general_answer.content if hasattr(general_answer, "content") else str(general_answer)),
            ],
            "context": "General knowledge (no context used)",
            "answer": general_answer.content if hasattr(general_answer, "content") else str(general_answer),
        }

    # غير هيك، رجع الجواب من الملفات
    return {
        "chat_history": [
            HumanMessage(state["input"]),
            AIMessage(response["answer"]),
        ],
        "context": context_text,
        "answer": response["answer"],
    }


workflow.add_node("model", call_model)
memory = MemorySaver()
app = workflow.compile(checkpointer=memory)


def execute_user_query(query_text: str):
    """Execute QA workflow and return both answer and context."""
    config = {"configurable": {"thread_id": "abc123"}}
    result = app.invoke({"input": query_text}, config=config)
    return result  # نرجع كل شيء: answer + context
