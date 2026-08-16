from dotenv import load_dotenv

load_dotenv()


from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_mistralai import ChatMistralAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.vectorstores import Chroma


embedding = HuggingFaceEmbeddings()
vectorestore = Chroma(persist_directory="chroma_db", embedding_function=embedding)
retriever = vectorestore.as_retriever(search_type="mmr", search_kwargs={"k": 4, "fetch_k": 10, "lambda_mult": 0.5})


llm=ChatMistralAI(model="mistral-small-2506")

prompt= ChatPromptTemplate.from_messages([
     ("system",""" You are an helpfull ai assistant
         use only the information provided to answer the question, if answer is not available in the information provided, 
say "the information is not available in the context" and do not make up an answer.
         """),
        (
            "human",
                    """Context:
                    {context}
                    
    Question:
                    {question}
                    """)
        ])
            
            
print("Rag system created ")

print("press 0 to exit ")

while True:
    query = input("You :")
    if query == "0":
        break

    docs = retriever.invoke(query)

    context = "\n\n".join(
    [doc.page_content for doc in docs]
    )    
    
    
    final_prompt = prompt. invoke({
        "context" : context,
        "question": query
        })

    response = llm.invoke(final_prompt)

    print(f"\n AI: {response.content}")  
         
    

                                         
                                    
            








