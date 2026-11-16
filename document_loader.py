
from pathlib import Path

from llama_index.core import SimpleDirectoryReader


SUPPORTED_EXTENSIONS = {".pdf", ".txt"}


def load_documents(input_dir="documents"):

    folder = Path(input_dir)

    # 1. Check whether the folder exists
    if not folder.exists():
        raise FileNotFoundError(
            f"Document folder does not exist: {folder}"
        )

    # 2. Check whether the path is a directory
    if not folder.is_dir():
        raise NotADirectoryError(
            f"Expected a directory, but found a file: {folder}"
        )

    # 3. Find supported PDF and TXT files
    files = sorted(
        file for file in folder.iterdir()
        if file.is_file()
        and file.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not files:
        raise FileNotFoundError(
            "No PDF or TXT files found in the documents folder."
        )

    loaded_documents = []
    failed_files = []

    # 4. Load each file separately
    for file in files:

        try:
            reader = SimpleDirectoryReader(
                input_files=[str(file)]
            )

            file_documents = reader.load_data()

            # 5. Reject empty document content
            valid_documents = [
                document
                for document in file_documents
                if document.text and document.text.strip()
            ]

            if not valid_documents:
                failed_files.append(
                    (file.name, "No readable text found.")
                )
                continue

            loaded_documents.extend(valid_documents)

        except Exception as error:

            failed_files.append(
                (file.name, str(error))
            )

    # 6. Display loading summary
    print("Supported files found:", len(files))
    print("Successfully loaded documents:", len(loaded_documents))
    print("Failed files:", len(failed_files))

    for filename, reason in failed_files:
        print(f"WARNING: {filename} - {reason}")

    # 7. Stop if no usable documents were loaded
    if not loaded_documents:
        raise RuntimeError(
            "No readable PDF or TXT documents were loaded."
        )

    return loaded_documents
