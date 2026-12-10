from dotenv import load_dotenv

load_dotenv()  # reads .env into environment variables

from langchain.chat_models import init_chat_model

# The key never appears in code: ChatGroq finds GROQ_API_KEY by itself.
llm = init_chat_model("groq:openai/gpt-oss-20b")
