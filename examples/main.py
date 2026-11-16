import os
from dotenv import load_dotenv # Reads your .env file
from google import genai
from google.genai import types

# Load Environment variables from .env
load_dotenv() # Reads your .env file

# Get the Google API Key
api_key = os.getenv("GOOGLE_API_KEY") # Gets your API Key

if not api_key:
    raise ValueError("Google API Key not found. Check your .env file.")

# Connect to Google AI
client = genai.Client(api_key = api_key) # Connect python to Google's API

# Give the text we want to convert
text = "This smartphone has a long battery life and fast charging."

# Generate the embedding
result = client.models.embed_content(
    model = "gemini-embedding-2",
    contents = text,
    config = types.EmbedContentConfig(
        output_dimensionality = 768 # We are asking Google to return an embedding containing 768 numbers
    )

) # embed_content() - Converts text into an embedding

# Get the numerical vector
embedding = result.embeddings[0].values # Stores the resulting list of numbers

# Display the result
print("Original text:", text)
print("First 10 values of the Embedding vector:", embedding[:10])
print("Total embedding vector length:", len(embedding)) # Count the numbers in the vector