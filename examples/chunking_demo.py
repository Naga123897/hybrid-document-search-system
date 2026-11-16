# Import the document loader
from llama_index.core import SimpleDirectoryReader
# SimpleDirectoryReader = Reads documents from a folder

# Import the text splitter
from llama_index.core.node_parser import SentenceSplitter
# SentenceSplitter = Splits text into smaller pieces

# Load the documents from the documents folder
documents = SimpleDirectoryReader(input_dir="documents").load_data()
# (input_dir="documents") = Tells Python Where the documents are

# Create the chunking configuration
splitter = SentenceSplitter(
    chunk_size = 100, # Sets the maximum chunk size for demonstration
    chunk_overlap = 20 # Keeps 20 tokens overlapping between chunks
)

# Split documents into chunks
chunks = splitter.get_nodes_from_documents(documents)
# get_nodes_from_documents(documents) = Create chunks from the loaded documents


# Display the results
print("total documents:", len(documents))
print("total chunks:", len(chunks))

# Display each chunk
for i, chunk in enumerate(chunks, start = 1): # enumerate() - Gives each chunk a number
    print("\n----------------------------")
    print("Chunk Number:", i)
    print("-----------------------------")
    print(chunk.text) #chunk.text =  Gets the actual text inside a chunk