from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpointEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv
load_dotenv()


video_id = "YKZCU0ynEbs"

try:
    ytt_api = YouTubeTranscriptApi()
    transcript_list = ytt_api.fetch(video_id)

    transcript = " ".join([snippet.text for snippet in transcript_list])
    print(transcript)

except TranscriptsDisabled:
    print("Transcript is disabled for this video")
splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=10)
chunks=splitter.create_documents([transcript])
# for i, chunk in enumerate(chunks):
#     print(f"Chunk {i+1}: {chunk.page_content}\n")
embeddings= HuggingFaceEndpointEmbeddings(model="sentence-transformers/all-mpnet-base-v2")
vector_store=Chroma(
    collection_name="youtube_collection",
    embedding_function=embeddings,
    persist_directory="./Youtube_langchain_db3"
)

vector_store.add_documents(chunks)
print("Done")
