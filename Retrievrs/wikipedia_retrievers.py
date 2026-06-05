# from langchain_community.retrievers import WikipediaRetriever

# retriever = WikipediaRetriever()
# # docs = retriever.invoke("Ai will take away jobs")
# # print(docs[0].page_content)
# docs = retriever.invoke("TOKYO GHOUL")
# print(docs)
import wikipedia

# Test a direct search
results = wikipedia.search("LangChain")
print(results)

# Test a page fetch
page = wikipedia.page(results[0], auto_suggest=False)
print(page.summary)