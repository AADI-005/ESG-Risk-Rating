# =========================
# Install Dependencies
# =========================
pip install tika transformers sentencepiece nltk pandas

# =========================
# Imports
# =========================
import re
import string
import pandas as pd
import nltk

from tika import parser
from transformers import pipeline

nltk.download("punkt")

# =========================
# PDF Parser
# =========================
class PDFParser:

    def __init__(self, pdf_path):
        self.pdf_path = pdf_path

    def extract_text(self):
        pdf = parser.from_file(self.pdf_path)
        self.text = pdf["content"]
        return self.text

    def clean_text(self):

        # Remove non-ascii characters
        printable = set(string.printable)
        text = "".join(filter(lambda x: x in printable, self.text))

        # Remove tabs
        text = re.sub(r"\t+", " ", text)

        # Merge wrapped lines
        fragments = []
        prev = ""

        for line in re.split(r"\n+", text):

            if line.isupper():
                prev = "."

            elif line and (
                line.startswith(" ")
                or line[0].islower()
                or not prev.endswith(".")
            ):
                prev = f"{prev} {line}"

            else:
                fragments.append(prev)
                prev = line

        fragments.append(prev)

        sentences = []

        for line in fragments:

            url_pattern = (
                r"((http|https)\:\/\/)?"
                r"[a-zA-Z0-9\.\/\?\:@\-_=#]+\."
                r"([a-zA-Z]){2,6}"
                r"([a-zA-Z0-9\.\&\/\?\:@\-_=#])*"
            )

            line = re.sub(url_pattern, " ", line)
            line = re.sub(r"^\s?\d+(.*)$", r"\1", line)
            line = re.sub(r"\d{5,}", " ", line)
            line = re.sub(r"\.+", ".", line)

            line = line.strip()
            line = re.sub(r"\s+", " ", line)

            for sentence in nltk.sent_tokenize(line):

                sentence = sentence.lower().strip()

                if (
                    "table of contents" not in sentence
                    and len(sentence) > 5
                ):
                    sentences.append(sentence)

        return sentences


# =========================
# Zero-Shot ESG Classifier
# =========================
class ESGClassifier:

    def __init__(self, model_name):
        self.model = pipeline(
            "zero-shot-classification",
            model=model_name
        )

    def classify(self, texts, categories):

        return self.model(
            texts,
            categories,
            multi_label=True,
            hypothesis_template="This text is about {}."
        )

    def label_text(self, texts, category_dict):

        categories = list(category_dict.keys())

        results = self.classify(texts, categories)

        df = pd.DataFrame(results)

        return df


# =========================
# ESG Categories
# =========================
esg_categories = {
    "emissions": "E",
    "natural resources": "E",
    "pollution": "E",
    "diversity and inclusion": "S",
    "philanthropy": "S",
    "health and safety": "S",
    "training and education": "S",
    "transparency": "G",
    "corporate compliance": "G",
    "board accountability": "G"
}

# =========================
# Parse PDF
# =========================
pdf_url = "DFS-ANNUAL-REPORT-ENGLISH-2025-26.pdf"

parser_obj = PDFParser(pdf_url)

parser_obj.extract_text()

sentences = parser_obj.clean_text()

print(f"Total sentences extracted: {len(sentences)}")

# =========================
# ESG Classification
# =========================

# Faster model
model_name = "microsoft/deberta-base-mnli"

classifier = ESGClassifier(model_name)

# Sample first 100 sentences
sample_sentences = sentences[:100]

results = classifier.classify(
    sample_sentences,
    list(esg_categories.keys())
)

df = pd.DataFrame(results)

print(df.head())