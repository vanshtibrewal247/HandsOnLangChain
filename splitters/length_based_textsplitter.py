from langchain_text_splitters import CharacterTextSplitter


splitter = CharacterTextSplitter(chunk_size=100, chunk_overlap=0,separator=" ")
text="""
Artificial Intelligence (AI) has become one of the most transformative technologies of the modern era, influencing industries ranging from healthcare and finance to education and entertainment. AI systems are designed to perform tasks that typically require human intelligence, such as understanding language, recognizing patterns, solving problems, and making decisions. Recent advancements in machine learning, particularly deep learning and large language models, have significantly expanded the capabilities of AI applications. Businesses are increasingly adopting AI to automate repetitive tasks, improve customer experiences, and gain valuable insights from large volumes of data. In healthcare, AI assists doctors in diagnosing diseases, analyzing medical images, and developing personalized treatment plans. In education, intelligent tutoring systems provide customized learning experiences for students based on their strengths and weaknesses. Despite its numerous benefits, AI also presents challenges related to privacy, security, bias, and job displacement. Researchers and policymakers continue to work on developing ethical guidelines and regulations to ensure that AI technologies are used responsibly and fairly. As AI continues to evolve, it is expected to play an even greater role in shaping the future of society, creating new opportunities for innovation while requiring careful consideration of its potential risks and impacts on humanity.


"""
chunks = splitter.split_text(text)
print(chunks)