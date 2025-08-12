import os
import re
import json
import logging
from datetime import datetime
from typing import Optional, Dict
from docx import Document
import pdfplumber
import fitz
from openai import OpenAI
import openpyxl
import difflib

# Configuration
CURRENT_YEAR = 2024
NEXT_YEAR = CURRENT_YEAR + 1
FUTURE_YEAR = NEXT_YEAR + 1  # 2026
TRACKER_FILE = "processed_tracker.json"
LOG_FILE = "process_log.txt"
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.FileHandler(LOG_FILE), logging.StreamHandler()],
)


class FileProcessor:
    def __init__(
        self, input_folder: str = "sharepoint_docs", output_folder: str = "output_docs"
    ):
        """Initialize FileProcessor with customizable folder paths."""
        self.input_folder = input_folder
        self.output_folder = output_folder
        self.processed_files = self._load_tracker()
        self.client = OpenAI(api_key=OPENAI_API_KEY)
        self.current_date = datetime(2025, 6, 9)  # Current date: June 09, 2025

    def _load_tracker(self) -> Dict:
        """Load processed files tracker from JSON."""
        try:
            with open(TRACKER_FILE, "r") as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            return {}

    def _update_tracker(self, filename: str, checksum: str):
        """Update tracker with file processing details."""
        self.processed_files[filename] = {
            "checksum": checksum,
            "processed_at": datetime.now().isoformat(),
        }
        with open(TRACKER_FILE, "w") as f:
            json.dump(self.processed_files, f, indent=2)

    def _get_file_checksum(self, filepath: str) -> str:
        """Calculate file checksum based on size and modification time."""
        stat = os.stat(filepath)
        return f"{stat.st_size}_{stat.st_mtime}"

    def _should_process(self, filepath: str) -> bool:
        """Check if file should be processed based on checksum."""
        filename = os.path.basename(filepath)
        checksum = self._get_file_checksum(filepath)

        if filename in self.processed_files:
            if self.processed_files[filename]["checksum"] == checksum:
                logging.info(f"Skipping already processed file: {filename}")
                return False
        return True

    def _regex_replace(self, text: str) -> str:
        """Perform regex-based year replacements dynamically with context."""
        # Step 1: Protect date patterns by replacing them with placeholders
        date_placeholder = "___DATE_{}___"
        date_counter = 0
        date_dict = {}

        # Match dates like "30th May, 2024" or "March 31, 2024"
        def store_date(match):
            nonlocal date_counter
            date_str = match.group(0)
            placeholder = date_placeholder.format(date_counter)
            date_dict[placeholder] = date_str
            date_counter += 1
            return placeholder

        # Protect specific date formats
        text = re.sub(
            r"(March 31|30th May|\d{1,2}(?:st|nd|rd|th)?\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)), \d{4}",
            store_date,
            text,
        )

        # Step 2: Handle compound patterns (meeting codes, fiscal years)

        # Replace meeting code (e.g., BoD/2024-25/01 -> BoD/2025-26/01)
        def meeting_code_replacer(match):
            start_year = int(match.group(1))
            end_year = match.group(2)
            suffix = match.group(3)
            if start_year == CURRENT_YEAR:
                return f"BoD/{NEXT_YEAR}-{NEXT_YEAR % 100 + 1:02d}/{suffix}"  # 2024-25 -> 2025-26
            elif start_year == NEXT_YEAR:
                return f"BoD/{FUTURE_YEAR}-{FUTURE_YEAR % 100:02d}/{suffix}"  # 2025-26 -> 2026-27
            return match.group(0)

        text = re.sub(r"BoD/(\d{4})-(\d{2})/(\d{2})", meeting_code_replacer, text)

        # Replace fiscal year (e.g., 2024-25 -> 2025-26, 2024-2025 -> 2025-2026)
        def fiscal_year_replacer(match):
            start_year = int(match.group(1))
            end_year = match.group(2)
            # Determine the fiscal year end date (March 31 of the next year)
            fiscal_end_year = start_year + 1
            fiscal_end_date = datetime(fiscal_end_year, 3, 31)

            # Update only if the fiscal year has ended (before current date)
            if fiscal_end_date < self.current_date:
                if len(end_year) == 2:
                    return f"{start_year + 1}-{(start_year + 1) % 100 + 1:02d}"  # 2024-25 -> 2025-26
                elif len(end_year) == 4:
                    return (
                        f"{start_year + 1}-{start_year + 2}"  # 2024-2025 -> 2025-2026
                    )
            return match.group(0)  # No change if fiscal year is current or future

        text = re.sub(r"\b(\d{4})-(\d{2,4})\b", fiscal_year_replacer, text)

        # Step 3: Handle standalone years (not in dates, since dates are protected)
        text = re.sub(rf"\b{CURRENT_YEAR}\b(?![-/\d])", str(NEXT_YEAR), text)

        # Step 4: Restore dates and update them contextually
        def specific_date_replacer(placeholder):
            date_str = date_dict.get(placeholder, placeholder)
            match = re.match(
                r"(March 31|30th May|\d{1,2}(?:st|nd|rd|th)?\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)), (\d{4})",
                date_str,
            )
            if not match:
                return date_str

            month_day = match.group(1)  # e.g., "March 31" or "30th May"
            year = int(match.group(2))

            # Parse the month and day to create a datetime object
            try:
                month_map = {
                    "january": 1,
                    "february": 2,
                    "march": 3,
                    "april": 4,
                    "may": 5,
                    "june": 6,
                    "july": 7,
                    "august": 8,
                    "september": 9,
                    "october": 10,
                    "november": 11,
                    "december": 12,
                }
                month_day_lower = month_day.lower()
                month = None
                day = None
                for m in month_map:
                    if m in month_day_lower:
                        month = month_map[m]
                        day_str = re.search(r"\d{1,2}(?:st|nd|rd|th)?", month_day_lower)
                        if day_str:
                            day = int(re.sub(r"(st|nd|rd|th)", "", day_str.group()))
                        break
                if month and day:
                    date = datetime(year, month, day)
                    # Only update if the date is in the past
                    if date < self.current_date:
                        return f"{month_day}, {year + 1}"
            except (ValueError, TypeError):
                pass
            return date_str  # No change if date is in the future or parsing fails

        # Restore dates and apply contextual updates
        for placeholder in date_dict:
            text = text.replace(placeholder, specific_date_replacer(placeholder))

        return text

    def _gpt_fallback(self, text: str) -> str:
        """Use OpenAI GPT to update text if regex fails."""
        try:
            response = self.client.chat.completions.create(
                model="gpt-4",
                messages=[
                    {
                        "role": "system",
                        "content": f"Update all references to {CURRENT_YEAR} to {NEXT_YEAR}, maintaining context and formatting. Do not update dates or fiscal years that are in the future relative to June 09, 2025.",
                    },
                    {"role": "user", "content": text},
                ],
                temperature=0.1,
            )
            return response.choices[0].message.content
        except Exception as e:
            logging.error(f"GPT-4 fallback failed: {str(e)}")
            return text

    def guess_filename(self, query: str, search_folder: str = None) -> Optional[str]:
        """Find the closest matching filename in the specified folder using fuzzy matching with token overlap."""
        try:
            # Use the specified folder or fall back to self.input_folder
            folder = search_folder if search_folder is not None else self.input_folder

            # List files in the folder
            files = os.listdir(folder)
            if not files:
                logging.warning(f"No files found in folder: {folder}")
                return None

            # Log the available files for debugging
            logging.info(f"Files in {folder}: {', '.join(files)}")

            # Normalize the query and remove stopwords
            stopwords = {
                "the",
                "a",
                "an",
                "document",
                "file",
                "update",
                "change",
                "modify",
                "revise",
                "edit",
            }
            normalized_query = re.sub(r"[_-]", " ", query.lower()).strip()
            query_tokens = set(normalized_query.split()) - stopwords

            # Skip query if it's empty after normalization and stopword removal
            if not query_tokens:
                logging.warning(
                    "Query is empty after normalization and stopword removal"
                )
                return None

            # Score each filename based on token overlap
            best_match = None
            best_score = 0
            for filename in files:
                # Normalize the filename
                normalized_filename = re.sub(r"[_-]", " ", filename.lower()).strip()
                filename_tokens = set(normalized_filename.split())

                # Calculate overlap score (number of query tokens present in filename)
                overlap = len(query_tokens.intersection(filename_tokens))
                # Require at least 30% of query tokens to match for a "reasonable" match
                required_overlap = len(query_tokens) * 0.3

                if overlap > best_score and overlap >= required_overlap:
                    best_score = overlap
                    best_match = filename

            # If a reasonable match is found, return it
            if best_match:
                logging.info(
                    f"Found match for query '{query}' in {folder}: {best_match} (score: {best_score})"
                )
                return best_match

            # Fallback to difflib.get_close_matches if no token overlap match
            logging.info(
                f"No token overlap match for query '{query}' in {folder}, falling back to difflib"
            )
            matches = difflib.get_close_matches(query, files, n=1, cutoff=0.5)
            if matches:
                logging.info(
                    f"Difflib found match for query '{query}' in {folder}: {matches[0]}"
                )
                return matches[0]

            # No match found
            logging.info(f"No match found for query: {query} in {folder}")
            return None

        except Exception as e:
            logging.error(f"Error in fuzzy filename matching: {str(e)}")
            return None

    def process_docx(self, filepath: str) -> Optional[str]:
        """Process .docx file while preserving formatting."""
        try:
            doc = Document(filepath)
            modified = False

            for para in doc.paragraphs:
                original = para.text
                updated = self._regex_replace(original)
                if updated != original:
                    para.text = updated
                    modified = True

            for table in doc.tables:
                for row in table.rows:
                    for cell in row.cells:
                        original = cell.text
                        updated = self._regex_replace(original)
                        if updated != original:
                            cell.text = updated
                            modified = True

            if modified:
                output_path = os.path.join(
                    self.output_folder, os.path.basename(filepath)
                )
                doc.save(output_path)
                return output_path
            return None

        except Exception as e:
            logging.error(f"Error processing DOCX {filepath}: {str(e)}")
            return None

    def process_pdf(self, filepath: str) -> Optional[str]:
        """Process PDF file while preserving layout."""
        try:
            modified = False
            doc = fitz.open(filepath)

            for page in doc:
                text_instances = []

                with pdfplumber.open(filepath) as pdf:
                    pdf_page = pdf.pages[page.number]
                    text = pdf_page.extract_text()
                    if not text:
                        continue

                    updated_text = self._regex_replace(text)
                    if updated_text == text:
                        updated_text = self._gpt_fallback(text)
                        if updated_text == text:
                            continue

                    modified = True
                    for block in pdf_page.extract_words():
                        original = block["text"]
                        updated = self._regex_replace(original)
                        if updated != original:
                            text_instances.append(
                                (
                                    block["x0"],
                                    block["top"],
                                    block["x1"],
                                    block["bottom"],
                                    updated,
                                )
                            )

                for inst in text_instances:
                    rect = fitz.Rect(inst[0], inst[1], inst[2], inst[3])
                    page.add_redact_annot(rect)
                    page.apply_redactions()
                    page.insert_text(
                        rect.bl + (0, -2),
                        inst[4],
                        fontsize=8,
                        fontname="helv",
                        color=(0, 0, 0),
                    )

            if modified:
                output_path = os.path.join(
                    self.output_folder, os.path.basename(filepath)
                )
                doc.save(output_path)
                return output_path
            return None

        except Exception as e:
            logging.error(f"Error processing PDF {filepath}: {str(e)}")
            return None

    def process_xlsx(self, filepath: str) -> Optional[str]:
        """Process .xlsx file, updating string cells with year replacements."""
        try:
            workbook = openpyxl.load_workbook(filepath)
            modified = False

            for sheet in workbook.worksheets:
                for row in sheet.iter_rows():
                    for cell in row:
                        if isinstance(cell.value, str):
                            original = cell.value
                            updated = self._regex_replace(original)
                            if updated != original:
                                cell.value = updated
                                modified = True

            if modified:
                output_path = os.path.join(
                    self.output_folder, os.path.basename(filepath)
                )
                workbook.save(output_path)
                return output_path
            return None

        except Exception as e:
            logging.error(f"Error processing XLSX {filepath}: {str(e)}")
            return None

    def process_txt(self, filepath: str) -> Optional[str]:
        """Process .txt file by applying regex replacements."""
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                content = f.read()

            original = content
            updated = self._regex_replace(original)
            if updated == original:
                return None  # No changes needed

            output_path = os.path.join(self.output_folder, os.path.basename(filepath))
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(updated)
            return output_path

        except Exception as e:
            logging.error(f"Error processing TXT {filepath}: {str(e)}")
            return None

    def process_file(self, filepath: str):
        """Process a single file based on its extension."""
        if not self._should_process(filepath):
            return

        filename = os.path.basename(filepath)
        logging.info(f"Processing file: {filename}")

        output_path = None
        if filename.lower().endswith(".docx"):
            output_path = self.process_docx(filepath)
        elif filename.lower().endswith(".pdf"):
            output_path = self.process_pdf(filepath)
        elif filename.lower().endswith(".xlsx"):
            output_path = self.process_xlsx(filepath)
        elif filename.lower().endswith(".txt"):  # Add support for .txt files
            output_path = self.process_txt(filepath)
        else:
            logging.warning(f"Unsupported file extension for: {filename}")
            return

        if output_path:
            checksum = self._get_file_checksum(filepath)
            self._update_tracker(filename, checksum)
            logging.info(f"Successfully processed: {filename} -> {output_path}")
        else:
            logging.info(f"No modifications needed for: {filename}")

    def process_folder(self):
        """Process all supported files in the input folder."""
        if not os.path.exists(self.input_folder):
            logging.error(f"Input folder not found: {self.input_folder}")
            return

        os.makedirs(self.output_folder, exist_ok=True)

        for filename in os.listdir(self.input_folder):
            if filename.lower().endswith((".docx", ".pdf", ".xlsx")):
                filepath = os.path.join(self.input_folder, filename)
                self.process_file(filepath)


if __name__ == "__main__":
    processor = FileProcessor(
        input_folder="sharepoint_docs", output_folder="output_docs"
    )
    processor.process_folder()
    logging.info("Processing complete.")
