import os
import re

raw_dir = r"C:\Users\Stellmedia\Desktop\Stell Media Rag\rag-service\raw-data"
out_dir = r"C:\Users\Stellmedia\Desktop\Stell Media Rag\rag-service\data"

os.makedirs(out_dir, exist_ok=True)

nav_pattern = r"^(About\nSolutions\nIndustries\nTechStack\nBlogs\nFAQ\nContact Us\n)"
footer_pattern = r"(?s)We design AI systems, software products, and automations.*?Accept all\n?"

processed_files = 0
excluded_files = []
flagged_files = []

duplicates = {
    "stelltech.ai_industries_ecommerce.md": "stelltech.ai_industries_e-commerce.md",
    "stelltech.ai_industries_it-and-consulting.md": "stelltech.ai_industries_it-consulting.md"
}

for fname in os.listdir(raw_dir):
    if not fname.endswith(".md"):
        continue
    
    with open(os.path.join(raw_dir, fname), "r", encoding="utf-8") as f:
        content = f.read()

    # Apply duplicate logic manually to list them as excluded stubs specifically for the duplicates
    if fname in duplicates:
        excluded_files.append((fname, f"Stub/duplicate of {duplicates[fname]}"))
        continue
        
    # Exclude 404 pages
    if "404 Not Found" in content or content.startswith("Not Found\n"):
        excluded_files.append((fname, "404 Error Page"))
        continue

    # Clean the content
    clean_content = re.sub(nav_pattern, "", content)
    clean_content = re.sub(footer_pattern, "", clean_content).strip()

    # Exclude stubs
    if "This is the /" in clean_content or len(clean_content) < 50:
        excluded_files.append((fname, "Stub/Placeholder content"))
        continue
        
    # Flag broken files (e.g., FAQ with missing answers)
    # Simple heuristic: If there are more than 3 question marks but the content is short or has many sequential questions
    questions = re.findall(r"^.*?\?$", clean_content, re.MULTILINE)
    if len(questions) > 3 and "faq" in fname.lower():
        flagged_files.append((fname, "Missing answers for listed questions"))

    # Write cleaned content
    with open(os.path.join(out_dir, fname), "w", encoding="utf-8") as f:
        f.write(clean_content)
    processed_files += 1

print(f"Total raw files: {len(os.listdir(raw_dir))}")
print(f"Cleaned files in data/: {processed_files}")
print("\nExcluded Files:")
for f, r in excluded_files:
    print(f"- {f}: {r}")

print("\nFlagged Files (Needs Manual Review):")
for f, r in flagged_files:
    print(f"- {f}: {r}")
