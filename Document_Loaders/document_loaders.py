from langchain_community.document_loaders import CSVLoader

loader=CSVLoader("fte2026_annotated.csv")
data=loader.load()
print(data[0])