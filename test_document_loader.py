
import tempfile
import unittest

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from document_loader import load_documents


class DocumentLoaderTests(unittest.TestCase):

    def setUp(self):
        # Create a temporary directory for every test
        self.temp_dir = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp_dir.name)

    def tearDown(self):
        # Remove temporary files after every test
        self.temp_dir.cleanup()

    def create_file(self, filename):
        file_path = self.folder / filename
        file_path.write_text("Test document content")
        return file_path

    def mock_reader(self, outcomes):

        def reader_factory(input_files):

            filename = Path(input_files[0]).name
            outcome = outcomes[filename]

            reader = Mock()

            if isinstance(outcome, Exception):
                reader.load_data.side_effect = outcome
            else:
                reader.load_data.return_value = outcome

            return reader

        return patch(
            "document_loader.SimpleDirectoryReader",
            side_effect=reader_factory
        )

    # TEST 1: Missing folder
    def test_missing_folder(self):

        missing_folder = self.folder / "missing"

        with self.assertRaises(FileNotFoundError):
            load_documents(missing_folder)

    # TEST 2: Path is a file, not a folder
    def test_path_is_a_file(self):

        file_path = self.create_file("sample.txt")

        with self.assertRaises(NotADirectoryError):
            load_documents(file_path)

    # TEST 3: Empty folder
    def test_empty_folder(self):

        with self.assertRaises(FileNotFoundError):
            load_documents(self.folder)

    # TEST 4: Unsupported file types
    def test_unsupported_file_types(self):

        self.create_file("sample.docx")
        self.create_file("sample.csv")

        with self.assertRaises(FileNotFoundError):
            load_documents(self.folder)

    # TEST 5: Valid PDF and TXT files
    def test_valid_pdf_and_txt_files(self):

        self.create_file("sample.pdf")
        self.create_file("sample.txt")

        outcomes = {
            "sample.pdf": [
                SimpleNamespace(text="PDF document content")
            ],
            "sample.txt": [
                SimpleNamespace(text="TXT document content")
            ]
        }

        with self.mock_reader(outcomes):
            documents = load_documents(self.folder)

        self.assertEqual(len(documents), 2)

    # TEST 6: Empty document content
    def test_empty_document_content(self):

        self.create_file("empty.txt")

        outcomes = {
            "empty.txt": [
                SimpleNamespace(text=""),
                SimpleNamespace(text="   ")
            ]
        }

        with self.mock_reader(outcomes):
            with self.assertRaises(RuntimeError):
                load_documents(self.folder)

    # TEST 7: One failed file and one valid file
    def test_one_failed_file_and_one_valid_file(self):

        self.create_file("corrupted.pdf")
        self.create_file("valid.txt")

        outcomes = {
            "corrupted.pdf": Exception("Simulated corrupted PDF"),
            "valid.txt": [
                SimpleNamespace(text="Valid document content")
            ]
        }

        with self.mock_reader(outcomes):
            documents = load_documents(self.folder)

        self.assertEqual(len(documents), 1)
        self.assertEqual(
            documents[0].text,
            "Valid document content"
        )

    # TEST 8: All files are unreadable
    def test_all_files_unreadable(self):

        self.create_file("bad1.pdf")
        self.create_file("bad2.txt")

        outcomes = {
            "bad1.pdf": Exception("PDF reading failed"),
            "bad2.txt": Exception("TXT reading failed")
        }

        with self.mock_reader(outcomes):
            with self.assertRaises(RuntimeError):
                load_documents(self.folder)

    # TEST 9: Uppercase file extensions
    def test_uppercase_extensions(self):

        self.create_file("sample.PDF")
        self.create_file("sample.TXT")

        outcomes = {
            "sample.PDF": [
                SimpleNamespace(text="PDF content")
            ],
            "sample.TXT": [
                SimpleNamespace(text="TXT content")
            ]
        }

        with self.mock_reader(outcomes):
            documents = load_documents(self.folder)

        self.assertEqual(len(documents), 2)


if __name__ == "__main__":
    unittest.main()
