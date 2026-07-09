from pypdf import PdfReader

reader = PdfReader("aadhar.pdf")

print("PDF opened successfully!")

text = ""

for i, page in enumerate(reader.pages):
    print(f"Reading page {i + 1}...")

    page_text = page.extract_text()

    if page_text:
        text += page_text
    else:
        print(f"No text found on page {i + 1}")

print("\n==dir templates= EXTRACTED TEXT ===")
print(text)