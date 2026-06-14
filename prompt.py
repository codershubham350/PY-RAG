
from langchain_classic.vectorstores.chroma import Chroma 
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_classic.chains import RetrievalQA
from redundant_filter_retriever import RedundantFilterRetriever
from dotenv import load_dotenv
from langchain_classic.globals import set_debug

set_debug(True)
load_dotenv()

chat = ChatOpenAI()
embeddings = OpenAIEmbeddings()
db = Chroma(persist_directory="emb", embedding_function=embeddings)
# retriever = db.as_retriever()
retriever = RedundantFilterRetriever(
    embeddings=embeddings,
    chroma=db
    )

chain = RetrievalQA.from_chain_type(
    llm=chat,
    retriever=retriever,
     chain_type="stuff",
    # chain_type="map_reduce",
    #  chain_type="map_rerank",
    # chain_type="refine",
)


result = chain.run("What is an interesting fact about the English language?")
print(result)